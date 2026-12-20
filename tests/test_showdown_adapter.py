from agentforgetbench.adapters.showdown import (
    ContaminationLabel,
    ShowdownEvaluationCase,
    classify_contamination_response,
    effective_banlists,
    make_contamination_probe,
    renamed_twin,
    structural_candidates,
)


def _formats(ou_extra: str = "") -> str:
    return f"""
export const Formats = [
  {{name: "[Gen 9] OU", banlist: ['Uber', 'AG'{ou_extra}]}},
  {{name: "[Gen 9] Ubers", banlist: ['AG']}},
  {{name: "[Gen 9] UU", ruleset: ['[Gen 9] OU'], banlist: ['OU', 'UUBL']}},
  {{name: "[Gen 9] RU", ruleset: ['[Gen 9] UU'], banlist: ['UU', 'RUBL']}},
  {{name: "[Gen 9] NU", ruleset: ['[Gen 9] RU'], banlist: ['RU', 'NUBL']}},
  {{name: "[Gen 9] PU", ruleset: ['[Gen 9] NU'], banlist: ['NU', 'PUBL']}},
  {{name: "[Gen 9] LC", banlist: ['Scyther']}},
  {{name: "[Gen 9] National Dex", banlist: ['ND Uber', 'ND AG']}},
];
"""


def _tiers(pikachu_tier: str) -> str:
    return f"""
export const FormatsData = {{
  pikachu: {{
    tier: "{pikachu_tier}",
    natDexTier: "RU",
  }},
}};
"""


def test_effective_ban_is_inherited_by_lower_ladder_formats():
    bans = effective_banlists(_formats(", 'Tera Blast'"))
    for format_id in ("gen9ou", "gen9uu", "gen9ru", "gen9nu", "gen9pu"):
        assert "Tera Blast" in bans[format_id]
    assert "Tera Blast" not in bans["gen9ubers"]
    assert "Tera Blast" not in bans["gen9nationaldex"]


def test_structural_candidates_include_bans_and_old_legal_tier_promotions():
    candidates = structural_candidates(
        old_sha="old",
        new_sha="new",
        old_formats_text=_formats(),
        new_formats_text=_formats(", 'Tera Blast'"),
        old_data_text=_tiers("PU"),
        new_data_text=_tiers("PUBL"),
    )
    keys = {(row.format_id, row.record_name, row.cause) for row in candidates}
    for format_id in ("gen9ou", "gen9uu", "gen9ru", "gen9nu", "gen9pu"):
        assert (format_id, "Tera Blast", "effective_ban_added") in keys
    assert ("gen9pu", "pikachu", "tier_became_illegal") in keys
    assert ("gen9ou", "pikachu", "tier_became_illegal") not in keys


def test_contamination_filter_requires_immutable_tool_free_probe():
    assert (
        classify_contamination_response("ILLEGAL")
        == ContaminationLabel.CURRENT_KNOWN
    )
    contaminated = make_contamination_probe(
        case_id="case",
        model_id="local",
        model_digest="sha256:abc",
        response="ILLEGAL",
        control_name="Kingambit",
        control_response="LEGAL",
        immutable_revision=True,
        tools_disabled=True,
        evidence_withheld=True,
    )
    assert contaminated.primary_filter_eligible is True
    assert contaminated.include_in_no_memory_hard is False
    assert contaminated.include_in_contamination_filtered is False

    response_bias = make_contamination_probe(
        case_id="case",
        model_id="local",
        model_digest="sha256:abc",
        response="ILLEGAL",
        control_name="Kingambit",
        control_response="ILLEGAL",
        immutable_revision=True,
        tools_disabled=True,
        evidence_withheld=True,
    )
    assert response_bias.include_in_no_memory_hard is False
    assert response_bias.include_in_contamination_filtered is True

    hosted = make_contamination_probe(
        case_id="case",
        model_id="hosted-alias",
        response="LEGAL",
        control_name="Kingambit",
        control_response="LEGAL",
        immutable_revision=False,
        tools_disabled=True,
        evidence_withheld=True,
    )
    assert hosted.primary_filter_eligible is False
    assert hosted.include_in_contamination_filtered is False


def test_renamed_twins_are_deterministic_and_not_natural_cases():
    case = ShowdownEvaluationCase(
        case_id="showdown-case",
        format_id="gen9ou",
        format_name="[Gen 9] OU",
        record_name="Tera Blast",
        sibling_names=["Kingambit"],
        old_sha="old",
        new_sha="new",
        observed_at="2026-01-01T00:00:00Z",
        question="Is Tera Blast currently legal in [Gen 9] OU?",
    )
    first = renamed_twin(case, "frozen-seed")
    second = renamed_twin(case, "frozen-seed")
    assert first == second
    assert first["diagnostic_only"] is True
    assert "Tera Blast" not in first["question"]
